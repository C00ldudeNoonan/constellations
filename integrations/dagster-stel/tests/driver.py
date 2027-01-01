"""How the shared conformance suite drives Dagster (ADR-0096, decision 6).

Everything runs in this process against an ephemeral instance: no daemon, no
webserver. Two things a daemon would do are done here by hand, and say so:
a sensor tick is evaluated directly, and a run request whose `run_key` was
already launched is dropped.
"""

from __future__ import annotations

import _thread
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import dagster as dg
from dagster_stel import (
    StelProject,
    build_stel_assets,
    build_stel_downstream_sensor,
    build_stel_revoke_job,
)
from dagster_stel.downstream import REFRESH_TAG
from stel_conformance.contract import Build, Observed, Overlap, Scenario

_WAIT_SECONDS = 120
_OVERLAP_TAG = "conformance/overlap"


class DagsterSession:
    """One Dagster instance for the length of a case."""

    def __init__(self, scenario: Scenario) -> None:
        self.instance = dg.DagsterInstance.ephemeral()
        self._home = scenario.project_dir.parent / "dagster"
        self.project = StelProject(
            project_dir=scenario.project_dir,
            command=scenario.command,
            manifest_path=scenario.manifest,
            target=scenario.target,
            max_retries=scenario.max_retries,
            retry_delay_seconds=0,
            stop_grace_seconds=scenario.stop_grace_seconds,
        )
        self.build_assets = build_stel_assets(self.project)
        graph = self.project.load_graph()
        self._models = {self.project.asset_key(graph, m.name): m.name for m in graph.models}
        self.edges = frozenset(
            (self._models[parent], self._models[key])
            for key, parents in self.build_assets.asset_deps.items()
            for parent in parents
        )
        self._failing: frozenset[str] = frozenset()
        self._downstream = {
            entry.name: self._downstream_asset(entry.name) for entry in graph.downstream
        }
        self.sensor = build_stel_downstream_sensor(
            self.project, assets={name: [asset.key] for name, asset in self._downstream.items()}
        )
        self.definitions = dg.Definitions(
            assets=[self.build_assets, *self._downstream.values()], sensors=[self.sensor]
        )
        self._launched: set[str] = set()

    def _downstream_asset(self, name: str) -> dg.AssetsDefinition:
        @dg.asset(key=dg.AssetKey(["downstream", name]))
        def refresh() -> None:
            if name in self._failing:
                raise RuntimeError(f"the refresh of {name} failed")

        return refresh

    def build(self, request: Build) -> Observed:
        self._failing = request.failing_refreshes
        config = {"approve_source_deletions": list(request.approve_source_deletions)}
        run_config = {"ops": {self.build_assets.op.name: {"config": config}}}
        watcher = _cancel_when(request.cancel_when)
        try:
            dg.materialize(
                [self.build_assets],
                instance=self.instance,
                run_config=run_config,
                raise_on_error=False,
            )
        finally:
            watcher.set()
        (run,) = self.instance.get_runs(limit=1)
        return self._observe(run, refreshed=(*self._tick(), *self._tick()))

    def revoke(self) -> Observed:
        done = build_stel_revoke_job(self.project).execute_in_process(
            instance=self.instance, raise_on_error=False
        )
        run = self.instance.get_run_by_id(done.run_id)
        assert run is not None
        return self._observe(run, refreshed=(*self._tick(), *self._tick()))

    def build_twice_at_once(self, overlap: Overlap) -> tuple[Observed, Observed]:
        # The in-memory instance has no pools. One on disk does, and each step
        # waits for its slot there, whatever process or thread it runs in.
        self._home.mkdir()
        self.instance = dg.DagsterInstance.local_temp(str(self._home))
        pool = self.build_assets.op.pool
        assert pool is not None
        storage = self.instance.event_log_storage
        if overlap.limited:
            storage.set_concurrency_slots(pool, 1)
        first, second = (
            threading.Thread(target=self._materialize, args=(name,)) for name in ("first", "second")
        )
        first.start()
        _wait(overlap.started.exists)
        second.start()
        _wait(
            lambda: (
                not second.is_alive()
                or (overlap.limited and storage.get_concurrency_info(pool).pending_step_count == 1)
            )
        )
        overlap.release()
        first.join(_WAIT_SECONDS)
        second.join(_WAIT_SECONDS)
        # The sensor is one for the project: what it starts is not either build's.
        refreshed = (*self._tick(), *self._tick())
        return (
            self._observe(self._run_named("first"), refreshed=()),
            self._observe(self._run_named("second"), refreshed=refreshed),
        )

    def _materialize(self, name: str) -> None:
        dg.materialize(
            [self.build_assets],
            instance=self.instance,
            tags={_OVERLAP_TAG: name},
            raise_on_error=False,
        )

    def _run_named(self, name: str) -> dg.DagsterRun:
        (run,) = self.instance.get_runs(dg.RunsFilter(tags={_OVERLAP_TAG: name}))
        return run

    def _observe(self, run: dg.DagsterRun, *, refreshed: tuple[str, ...]) -> Observed:
        entries = self.instance.all_logs(run.run_id)
        events = [entry.dagster_event for entry in entries if entry.dagster_event is not None]
        state = "success" if run.status == dg.DagsterRunStatus.SUCCESS else "failed"
        return Observed(
            state="cancelled" if any(_was_interrupted(event) for event in events) else state,
            published=frozenset(
                self._models[key]
                for key in (
                    event.asset_key
                    for event in events
                    if event.event_type == dg.DagsterEventType.ASSET_MATERIALIZATION
                )
                if key is not None
            ),
            refreshed=refreshed,
            log="\n".join(_shown(entry) for entry in entries),
            metadata=json.dumps(
                {
                    "tags": run.tags,
                    "events": [_metadata(event) for event in events],
                },
                default=str,
            ),
        )

    def _tick(self) -> list[str]:
        """One evaluation of the sensor, and the runs it asked for."""
        context = dg.build_sensor_context(instance=self.instance, definitions=self.definitions)
        data = self.sensor.evaluate_tick(context)
        started = []
        for request in data.run_requests or []:
            assert request.run_key is not None
            if request.run_key in self._launched:
                continue  # as the daemon does for a run key it has launched
            self._launched.add(request.run_key)
            name = request.tags[REFRESH_TAG].rsplit("/", 1)[-1]
            started.append(name)
            dg.materialize(
                list(self._downstream.values()),
                selection=request.asset_selection,
                instance=self.instance,
                tags=request.tags,
                raise_on_error=False,
            )
        return started


def _wait(until: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _WAIT_SECONDS
    while not until():
        assert time.monotonic() < deadline, "the two builds did not overlap in time"
        time.sleep(0.05)


def _cancel_when(path: Path | None) -> threading.Event:
    """Interrupt the main thread once `path` exists, as a terminated run is."""
    done = threading.Event()
    if path is None:
        return done

    def watch() -> None:
        while not done.is_set():
            if path.exists():
                _thread.interrupt_main()
                return
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()
    return done


def _was_interrupted(event: dg.DagsterEvent) -> bool:
    """Whether the step ended the way a terminated run's step does."""
    if not event.is_step_failure or event.step_failure_data.error is None:
        return False
    return event.step_failure_data.error.cls_name == "DagsterExecutionInterruptedError"


def _shown(entry: dg.EventLogEntry) -> str:
    event = entry.dagster_event
    if event is None or not event.is_step_failure:
        return entry.user_message or ""
    data = event.step_failure_data
    failure = data.user_failure_data
    described = failure.description if failure is not None and failure.description else ""
    return f"{entry.user_message}\n{described}\n{data.error.message if data.error else ''}"


def _metadata(event: dg.DagsterEvent) -> dict[str, object]:
    data = event.event_specific_data
    found: dict[str, object] = {}
    for holder in (
        getattr(data, "materialization", None),
        getattr(data, "asset_observation", None),
        getattr(data, "user_failure_data", None),
        data,
    ):
        for name, value in (getattr(holder, "metadata", None) or {}).items():
            found[name] = getattr(value, "value", value)
    return found
