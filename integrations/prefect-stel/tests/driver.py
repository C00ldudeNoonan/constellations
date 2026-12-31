"""How the shared conformance suite drives Prefect (ADR-0096, decision 6).

What a case is told was observed is read back from a real Prefect server: the
state of the flow run, its log, and the events the server stored. A build runs
in this process. A build that is to be cancelled runs as a deployment does, in
a process of its own under Prefect's runner, and is cancelled as a person would
cancel it: by asking the server.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID, uuid4

from flows import build_shop, revoke_shop
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import GlobalConcurrencyLimitCreate
from prefect.client.schemas.filters import LogFilter, LogFilterFlowRunId
from prefect.client.schemas.objects import FlowRun
from prefect.deployments import run_deployment
from prefect.events import emit_event
from prefect.runner import Runner
from prefect.states import Cancelling, State
from prefect_stel import StelProject
from stel_conformance.contract import Build, Observed, Overlap, Scenario

_T = TypeVar("_T")
_SETTLE_SECONDS = 30
_OVERLAP_SECONDS = 120
# How long a second build may go without starting stel before it counts as waiting:
# Prefect does not say that a run is waiting for a concurrency limit.
_WAITING_SECONDS = 5
_PUBLISHED = "prefect.asset.materialization.succeeded"
_STARTED = "prefect.task-run.Running"
_REFRESH_TASK = "refresh "


def forget_everything() -> None:
    with get_client(sync_client=True) as client:
        for variable in client.request("POST", "/variables/filter", json={}).json():
            client.delete_variable_by_name(variable["name"])


class PrefectSession:
    """One stel project under one Prefect server, for the length of a case."""

    def __init__(self, scenario: Scenario) -> None:
        self.settings: dict[str, Any] = {
            "project_dir": str(scenario.project_dir),
            "command": list(scenario.command),
            "manifest_path": str(scenario.manifest),
            "target": scenario.target,
            "max_retries": scenario.max_retries,
            "retry_delay_seconds": 0,
            "stop_grace_seconds": scenario.stop_grace_seconds,
        }
        project = StelProject(**self.settings)
        graph = project.load_graph()
        self._models = {project.asset_key(graph, m.name): m.name for m in graph.models}
        self.edges = graph.edges()
        self._limit = project.concurrency_limit(graph)

    def build(self, request: Build) -> Observed:
        parameters = {
            "project": self.settings,
            "failing_refreshes": sorted(request.failing_refreshes),
            "config": {"approve_source_deletions": list(request.approve_source_deletions)},
        }
        if request.cancel_when is None:
            return self.observe(_run(parameters))
        return self.observe(_run_and_cancel(parameters, request.cancel_when))

    def revoke(self) -> Observed:
        parameters: dict[str, Any] = {"project": self.settings}
        return self.observe(_ran(revoke_shop(**parameters, return_state=True)))

    def build_twice_at_once(self, overlap: Overlap) -> tuple[Observed, Observed]:
        parameters = {"project": self.settings, "failing_refreshes": [], "config": {}}
        with (
            _limited_to_one(self._limit) if overlap.limited else contextlib.nullcontext(),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(_run, parameters)
            deadline = time.monotonic() + _OVERLAP_SECONDS
            while not overlap.started.exists():
                assert time.monotonic() < deadline, "the first build did not start in time"
                time.sleep(0.05)
            second = pool.submit(_run, parameters)
            try:
                wait([second], timeout=_WAITING_SECONDS if overlap.limited else _OVERLAP_SECONDS)
            finally:
                overlap.release()
            return self.observe(first.result()), self.observe(second.result())

    def build_models(self, *models: str) -> UUID:
        """Build only these, or all of them, and return the flow run's id."""
        return _run(
            {"project": self.settings, "failing_refreshes": [], "config": {"models": models}}
        )

    def observe(self, run_id: UUID) -> Observed:
        events = flow_run_events(run_id)
        run, log = _run_and_log(run_id)
        assert run.state is not None
        if run.state.is_completed():
            state = "success"
        else:
            state = "cancelled" if run.state.is_cancelled() else "failed"
        started = [
            str(event["resource"]["prefect.resource.name"])
            for event in events
            if event["event"] == _STARTED
        ]
        return Observed(
            state=state,
            published=frozenset(
                self._models[event["resource"]["prefect.resource.id"]]
                for event in events
                if event["event"] == _PUBLISHED
            ),
            refreshed=tuple(
                name.removeprefix(_REFRESH_TASK)
                for name in started
                if name.startswith(_REFRESH_TASK)
            ),
            log=f"{log}\n{run.state.message or ''}",
            metadata=json.dumps(
                {"events": events, "run": run.model_dump(mode="json"), "variables": _variables()}
            ),
        )


def _variables() -> list[dict[str, Any]]:
    with get_client(sync_client=True) as client:
        return client.request("POST", "/variables/filter", json={}).json()


def _run_and_log(run_id: UUID) -> tuple[FlowRun, str]:
    which = LogFilter(flow_run_id=LogFilterFlowRunId(any_=[run_id]))
    with get_client(sync_client=True) as client:
        # Logs are sent in batches. The run's own last line comes after the rest.
        logs = _once(
            lambda: client.read_logs(which),
            lambda entries: any(
                entry.task_run_id is None and entry.message.startswith("Finished in state")
                for entry in entries
            ),
        )
        run = client.read_flow_run(run_id)
    return run, "\n".join(entry.message for entry in logs)


def flow_run_events(run_id: UUID) -> list[dict[str, Any]]:
    """What the server stored about one run, oldest first."""
    # Events are stored in the order they were sent, so when this one is there, so
    # are the others. It has to be found by the same query as they are: on SQLite
    # Prefect commits a batch of events before what they are related to, and between
    # the two an event can be found by its name and not by its flow run.
    flow_run = f"prefect.flow-run.{run_id}"
    last = f"prefect-stel.tests.{uuid4()}"
    emit_event(
        event=last,
        resource={"prefect.resource.id": "prefect-stel.tests"},
        related=[{"prefect.resource.id": flow_run, "prefect.resource.role": "flow-run"}],
    )
    events = _once(
        lambda: _read_events({"related": {"id": [flow_run]}}),
        lambda found: any(event["event"] == last for event in found),
    )
    return [event for event in events if event["event"] != last]


def _once(read: Callable[[], _T], settled: Callable[[_T], bool]) -> _T:
    """What `read` returns, as soon as the server has stored all of it."""
    deadline = time.monotonic() + _SETTLE_SECONDS
    while not settled(found := read()):
        assert time.monotonic() < deadline, "the server did not store what was sent in time"
        time.sleep(0.05)
    return found


def _read_events(which: dict[str, Any]) -> list[dict[str, Any]]:
    body = {"filter": {**which, "order": "ASC"}, "limit": 50}
    found: list[dict[str, Any]] = []
    with get_client(sync_client=True) as client:
        page = client.request("POST", "/events/filter", json=body).json()
        found += page["events"]
        while page["next_page"]:
            page = client.request("GET", page["next_page"]).json()
            found += page["events"]
    return found


def _run(parameters: dict[str, Any]) -> UUID:
    return _ran(build_shop(**parameters, return_state=True))


@contextlib.contextmanager
def _limited_to_one(name: str) -> Generator[None]:
    with get_client(sync_client=True) as client:
        client.create_global_concurrency_limit(GlobalConcurrencyLimitCreate(name=name, limit=1))
        try:
            yield
        finally:
            client.delete_global_concurrency_limit_by_name(name)


def _ran(state: State[Any]) -> UUID:
    run_id = state.state_details.flow_run_id
    assert run_id is not None
    return run_id


def _run_and_cancel(parameters: dict[str, Any], started: Path) -> UUID:
    """Run the flow as a deployment and cancel it once `started` exists."""
    runner = Runner(name="conformance", query_seconds=1, pause_on_shutdown=False)
    deployment = runner.add_flow(build_shop, name="conformance")
    assert isinstance(deployment, UUID)
    run = run_deployment(deployment, parameters=parameters, timeout=0)
    assert isinstance(run, FlowRun)
    done = threading.Event()

    def cancel() -> None:
        while not started.exists():
            if done.wait(0.05):
                return
        with get_client(sync_client=True) as client:
            client.set_flow_run_state(run.id, Cancelling(), force=True)

    canceller = threading.Thread(target=cancel, daemon=True)
    canceller.start()
    before = signal.getsignal(signal.SIGTERM)
    try:
        asyncio.run(runner.start(run_once=True, webserver=False))
    finally:
        done.set()
        canceller.join(timeout=_SETTLE_SECONDS)
        # The runner installs a handler of its own and leaves it there.
        signal.signal(signal.SIGTERM, before)
    return run.id
