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
from pathlib import Path

import dagster as dg
from dagster_stel import StelProject, build_stel_assets, build_stel_downstream_sensor
from dagster_stel.downstream import REFRESH_TAG
from stel_conformance.contract import Build, Observed, Scenario


class DagsterSession:
    """One Dagster instance for the length of a case."""

    def __init__(self, scenario: Scenario) -> None:
        self.instance = dg.DagsterInstance.ephemeral()
        self.project = StelProject(
            project_dir=scenario.project_dir,
            command=scenario.command,
            manifest_path=scenario.manifest,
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
            refreshed=(*self._tick(), *self._tick()),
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
