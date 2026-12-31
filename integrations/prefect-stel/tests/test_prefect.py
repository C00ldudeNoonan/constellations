"""What is particular to Prefect: what a run stores, and what it refuses."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import driver
import prefect
import pytest
from deployed import refresh_board
from driver import PrefectSession, flow_run_events
from prefect import flow
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import GlobalConcurrencyLimitCreate
from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterDeploymentId
from prefect.client.schemas.objects import CreatedBy, FlowRun
from prefect.concurrency.sync import concurrency
from prefect.runner import Runner
from prefect.settings import (
    PREFECT_API_URL,
    PREFECT_HOME,
    PREFECT_RESULTS_PERSIST_BY_DEFAULT,
    PREFECT_SERVER_ANALYTICS_ENABLED,
    temporary_settings,
)
from prefect.variables import Variable
from prefect_stel import (
    StelBuildConfig,
    StelBuildError,
    StelProject,
    StelRefreshError,
    StelRevokeError,
    build_stel,
    revoke_stel,
)
from prefect_stel import build as build_module
from prefect_stel.memory import variable_name
from stel_conformance import recordings
from stel_conformance.contract import Build
from stel_conformance.world import World

_LIMIT = "stel_shop"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path, "chain", real=None)


@pytest.fixture
def project(world: World) -> StelProject:
    return StelProject(**PrefectSession(world.scenario).settings)


@pytest.fixture
def one_slot() -> Any:
    with get_client(sync_client=True) as client:
        client.create_global_concurrency_limit(
            GlobalConcurrencyLimitCreate(name=_LIMIT, limit=1, active=True)
        )
        yield lambda: client.read_global_concurrency_limit_by_name(_LIMIT).active_slots
        client.delete_global_concurrency_limit_by_name(_LIMIT)


def _in_a_flow(call: Callable[[], object], **options: Any) -> Any:
    @flow(**options)
    def anything() -> None:
        call()

    return anything(return_state=True)


def test_the_tests_use_a_prefect_of_their_own_and_send_nothing(prefect_home: Path) -> None:
    assert PREFECT_HOME.value() == prefect_home
    assert PREFECT_API_URL.value().startswith("http://127.0.0.1:")
    assert os.environ["DO_NOT_TRACK"] == "1"
    assert PREFECT_SERVER_ANALYTICS_ENABLED.value() is False


def test_an_asset_is_reported_with_its_inputs_and_what_stel_said(world: World) -> None:
    world.given("first")

    events = flow_run_events(PrefectSession(world.scenario).build_models())
    (totals,) = [
        event
        for event in events
        if event["event"] == "prefect.asset.materialization.succeeded"
        and event["resource"]["prefect.resource.id"] == "stel://shop/totals"
    ]
    inputs = [
        related["prefect.resource.id"]
        for related in totals["related"]
        if related["prefect.resource.role"] == "asset"
    ]
    assert inputs == ["stel://shop/notes"]
    assert totals["payload"]["stel/relation"] == "db.main.totals"
    assert totals["payload"]["stel/rows_written"] == 2


def test_the_driver_waits_for_events_that_are_not_yet_tied_to_their_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1126: in CI a refresh that ran was not seen. Prefect stores a batch of
    events, and only then the runs they are related to."""
    sent: list[str] = []
    reads: list[dict[str, Any]] = []

    def read(which: dict[str, Any]) -> list[dict[str, Any]]:
        reads.append(which)
        if "related" not in which:
            return [{"event": sent[0]}]
        tied = [{"event": "early"}, {"event": "late"}, {"event": sent[0]}]
        return tied if len(reads) > 2 else tied[:1]

    monkeypatch.setattr(driver, "emit_event", lambda event, **_: sent.append(event))
    monkeypatch.setattr(driver, "_read_events", read)

    assert driver.flow_run_events(uuid4()) == [{"event": "early"}, {"event": "late"}]


def test_a_long_description_is_cut_to_what_prefect_accepts(world: World, tmp_path: Path) -> None:
    manifest = json.loads(world.scenario.manifest.read_text(encoding="utf-8"))
    for model in manifest["models"]:
        model["description"] = "d" * 3000
    described = tmp_path / "described.json"
    described.write_text(json.dumps(manifest), encoding="utf-8")
    world.given("first")
    session = PrefectSession(dataclasses.replace(world.scenario, manifest=described))

    events = flow_run_events(session.build_models())

    lengths = {
        len(event["resource"]["prefect.asset.description"])
        for event in events
        if event["event"] == "prefect.asset.materialization.succeeded"
    }
    assert lengths == {2500}


def test_a_target_changes_the_asset_the_limit_and_what_is_remembered() -> None:
    def named(target: str | None) -> tuple[str, str, str]:
        project = StelProject(
            project_dir="/p",
            command=["stel"],
            target=target,
            manifest_path=str(recordings.manifest_path(search=False)),
        )
        graph = project.load_graph()
        scope = project.scope(graph)
        return (
            project.asset_key(graph, "notes"),
            project.concurrency_limit(graph),
            variable_name("reported", scope, "notes"),
        )

    plain, prod = named(None), named("prod")
    assert plain[:2] == ("stel://shop/notes", "stel_shop")
    assert prod[:2] == ("stel://shop/prod/notes", "stel_shop_prod")
    assert plain[2] != prod[2]


def test_names_prefect_would_spell_the_same_are_remembered_apart() -> None:
    names = {variable_name("reported", "shop", name) for name in ("a_b", "a-b", "A_B", "a" * 400)}

    assert len(names) == 4
    assert all(len(name) <= 255 for name in names)


def test_a_project_saved_as_a_block_loads_as_it_was(project: StelProject) -> None:
    project.save("shop", overwrite=True)

    loaded = StelProject.load("shop")

    assert isinstance(loaded, StelProject)
    assert loaded.launch() == project.launch()


def test_building_one_model_selects_and_reports_one(world: World) -> None:
    world.given("first")
    session = PrefectSession(world.scenario)

    observed = session.observe(session.build_models("notes"))

    (call,) = world.calls()
    assert call[call.index("--select") + 1] == "notes"
    assert observed.published == {"notes"}  # the other rows stel printed are not this run's


@pytest.mark.parametrize("name", ["ntoes", "tag:nightly"])
def test_a_model_the_project_does_not_have_is_refused(
    world: World, project: StelProject, name: str
) -> None:
    config = StelBuildConfig(models=[name])
    state = _in_a_flow(lambda: build_stel(project, refresh={}, config=config))

    with pytest.raises(ValueError, match=name):
        state.result()
    assert world.calls() == []


def test_a_refresh_that_could_never_work_is_refused_before_stel_starts(
    world: World, project: StelProject
) -> None:
    async def later() -> None: ...

    @flow
    async def later_flow() -> None: ...

    for refresh, said in (
        ({"dashbord": lambda: None}, "dashbord"),
        ({"notes_board": later}, "asynchronous"),
        ({"notes_board": later_flow}, "asynchronous"),
    ):
        state = _in_a_flow(lambda refresh=refresh: build_stel(project, refresh=refresh))
        with pytest.raises(ValueError, match=said):
            state.result()
    assert world.calls() == []


def test_an_asynchronous_flow_and_no_flow_are_refused(world: World, project: StelProject) -> None:
    @flow
    async def nightly() -> None:
        build_stel(project, refresh={})

    with pytest.raises(RuntimeError, match="synchronous flow"):
        asyncio.run(nightly())
    with pytest.raises(RuntimeError, match="inside a Prefect flow"):
        build_stel(project, refresh={})
    assert world.calls() == []


@pytest.mark.parametrize(
    "started_by",
    [
        {"auto_scheduled": True},
        {"created_by": CreatedBy(id=uuid4(), type="AUTOMATION", display_value="late data")},
    ],
)
def test_a_run_nobody_typed_is_recognized(started_by: dict[str, Any]) -> None:
    assert build_module._started_by_no_one(FlowRun(flow_id=uuid4(), **started_by))
    assert not build_module._started_by_no_one(FlowRun(flow_id=uuid4()))


def test_an_approval_under_a_run_nobody_typed_is_refused_before_stel_starts(
    world: World, project: StelProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The schedule is on a parent flow, two levels above the build."""
    world.given("first")
    scheduled: list[UUID] = []
    monkeypatch.setattr(build_module, "_started_by_no_one", lambda run: run.id in scheduled)

    @flow
    def child() -> None:
        build_stel(project, refresh={}, config=StelBuildConfig(accept_cost=True))

    @flow
    def middle() -> None:
        child()

    @flow
    def nightly() -> None:
        scheduled.append(UUID(str(prefect.runtime.flow_run.id)))
        middle()

    with pytest.raises(StelBuildError, match="start that run by hand"):
        nightly()
    assert world.calls() == []


def test_a_flow_that_prefect_tries_again_does_not_repeat_an_approval(
    world: World, project: StelProject
) -> None:
    refused = recordings.load("guarded")["deletion_refused"]
    world.reply(refused.payload, refused.exit_code, for_ever=True)
    config = StelBuildConfig(accept_cost=True)

    state = _in_a_flow(lambda: build_stel(project, refresh={}, config=config), retries=1)

    with pytest.raises(StelBuildError, match="tried again"):
        state.result()
    assert len(world.calls()) == 1


def test_a_flow_that_prefect_tries_again_builds_again(world: World, project: StelProject) -> None:
    """With results kept, Prefect answers a retry from its cache unless told not to."""
    world.given("first", "unchanged")
    attempts = []

    def build_then_fail_once() -> None:
        build_stel(project, refresh={})
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("something after the build")

    with temporary_settings({PREFECT_RESULTS_PERSIST_BY_DEFAULT: True}):
        state = _in_a_flow(build_then_fail_once, retries=1)

    assert state.is_completed()
    assert len(world.calls()) == 2


def test_a_slot_that_never_comes_free_fails_the_run_and_names_the_limit(
    world: World, project: StelProject, one_slot: Callable[[], int]
) -> None:
    """A crashed run may keep its slot, so a wait without an end would hang."""
    impatient = project.model_copy(update={"slot_timeout_seconds": 1})
    with concurrency(_LIMIT):
        state = _in_a_flow(lambda: build_stel(impatient, refresh={}))

    with pytest.raises(StelBuildError, match=f"prefect gcl inspect {_LIMIT}"):
        state.result()
    assert world.calls() == []


def test_the_slot_is_held_until_the_refreshes_are_recorded(
    world: World, project: StelProject, one_slot: Callable[[], int]
) -> None:
    """A second build that started during a refresh would start it again."""
    world.given("first")
    during: list[int] = []

    state = _in_a_flow(
        lambda: build_stel(project, refresh={"notes_board": lambda: during.append(one_slot())})
    )

    assert state.is_completed()
    assert during == [1]
    assert one_slot() == 0


def test_a_failed_test_is_in_the_log_with_stel_s_message(tmp_path: Path) -> None:
    world = World(tmp_path, "tested", real=None)
    world.given("test_fails")

    observed = PrefectSession(world.scenario).build(Build())

    assert "Test matches_regex(note_id) on notes: failed: " in observed.log


def test_a_remembered_version_somebody_edited_is_not_believed(
    world: World, project: StelProject
) -> None:
    session = PrefectSession(world.scenario)
    world.given("first", "unchanged")
    session.build(Build())
    Variable.set(variable_name("reported", "shop", "notes"), "mine now", overwrite=True)

    assert "notes" in session.build(Build()).published


def _run_next(deployment: UUID, runner: Runner) -> threading.Thread:
    """What a worker does: run the deployment's next run, once there is one."""

    def work() -> None:
        with get_client(sync_client=True) as client:
            which = FlowRunFilter(deployment_id=FlowRunFilterDeploymentId(any_=[deployment]))
            before = len(client.read_flow_runs(flow_run_filter=which))
            while len(client.read_flow_runs(flow_run_filter=which)) == before:
                time.sleep(0.2)
        asyncio.run(runner.start(run_once=True, webserver=False))

    # With this thread's settings, which say where the tests' server is.
    context = contextvars.copy_context()
    thread = threading.Thread(target=context.run, args=(work,), daemon=True)
    thread.start()
    return thread


def test_a_deployment_is_waited_for_and_recorded_only_when_it_succeeded(
    world: World, project: StelProject, tmp_path: Path
) -> None:
    allowed = tmp_path / "allowed"
    runner = Runner(name="other-team", query_seconds=1, pause_on_shutdown=False)
    deployment = runner.add_flow(
        refresh_board, name="prod", parameters={"allowed": str(allowed)}
    )
    assert isinstance(deployment, UUID)
    refresh = {"notes_board": "refresh-board/prod"}
    world.given("first", "unchanged", "unchanged")

    worker = _run_next(deployment, runner)
    failed = _in_a_flow(lambda: build_stel(project, refresh=refresh))
    worker.join(timeout=60)
    with pytest.raises(StelRefreshError, match="notes_board"):
        failed.result()

    allowed.touch()
    worker = _run_next(deployment, runner)
    passed = _in_a_flow(lambda: build_stel(project, refresh=refresh))
    worker.join(timeout=60)
    assert passed.is_completed()

    # Delivered, so nothing is started: no worker is there to run it.
    assert _in_a_flow(lambda: build_stel(project, refresh=refresh)).is_completed()


@pytest.fixture
def revoking(tmp_path: Path) -> tuple[World, PrefectSession]:
    world = World(tmp_path, "revoked", real=None)
    return world, PrefectSession(dataclasses.replace(world.scenario, target="dev"))


def test_a_revoke_without_a_target_is_refused_before_stel_starts(
    world: World, project: StelProject
) -> None:
    """Otherwise a project that lets the profile choose would fail every night."""
    state = _in_a_flow(lambda: revoke_stel(project, refresh={}))

    with pytest.raises(ValueError, match="target"):
        state.result()
    assert world.calls() == []


def test_a_revoke_is_tried_again_only_when_stel_is_busy(
    revoking: tuple[World, PrefectSession],
) -> None:
    world, session = revoking
    revoke = world.recorded("revoke_again")
    busy = revoke.changed()
    held = recordings.load("held")["busy"].payload["metadata"]
    busy["metadata"] |= {"outcome": "busy", "error": held["error"]}
    world.reply(busy, 1)
    world.reply(revoke.payload, 0)

    assert session.revoke().state == "success"
    assert len(world.calls()) == 2


def test_an_unfinished_revoke_fails_once_with_what_to_do(
    revoking: tuple[World, PrefectSession],
) -> None:
    """Somebody's text is still readable: the run must not pass, or be repeated."""
    world, session = revoking
    payload = world.recorded("revoke").changed()
    error = {"code": "revocation_incomplete", "message": "still in: notes", "retryable": False}
    payload["metadata"] |= {
        "outcome": "failed", "error": {**error, "action": "Run `stel build --full-refresh`"},
    }  # fmt: skip
    world.reply(payload, 1)

    unfinished = session.revoke()

    assert unfinished.state == "failed"
    assert "still in: notes" in unfinished.log
    assert "stel build --full-refresh" in unfinished.log
    assert len(world.calls()) == 1
    # The share's id names what a person took back, and Prefect keeps its events.
    assert payload["revocations"][0]["share_id"] not in unfinished.metadata


def test_a_killed_revoke_says_it_is_still_due(revoking: tuple[World, PrefectSession]) -> None:
    world, session = revoking
    world.reply(world.recorded("revoke").payload, 137, behavior="cut")

    state = _in_a_flow(lambda: revoke_stel(StelProject(**session.settings), refresh={}))

    with pytest.raises(StelRevokeError, match="stays due"):
        state.result()


def test_a_revoke_waits_for_the_slot_of_the_builds(revoking: tuple[World, PrefectSession]) -> None:
    world, session = revoking
    project = StelProject(**session.settings).model_copy(update={"slot_timeout_seconds": 0.5})
    with get_client(sync_client=True) as client:
        client.create_global_concurrency_limit(
            GlobalConcurrencyLimitCreate(name="stel_shop_dev", limit=1)
        )
    try:
        with concurrency("stel_shop_dev"):
            state = _in_a_flow(lambda: revoke_stel(project, refresh={}))
    finally:
        with get_client(sync_client=True) as client:
            client.delete_global_concurrency_limit_by_name("stel_shop_dev")

    with pytest.raises(StelRevokeError, match="prefect gcl inspect stel_shop_dev"):
        state.result()
    assert world.calls() == []
