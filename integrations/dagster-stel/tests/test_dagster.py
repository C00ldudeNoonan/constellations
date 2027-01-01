"""What is particular to Dagster: the definitions, and what a run shows."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import dagster as dg
import pytest
from dagster._core.test_utils import create_run_for_test
from dagster_stel import (
    StelProject,
    build_stel_assets,
    build_stel_downstream_sensor,
    build_stel_revoke_job,
)
from dagster_stel.assets import CHECK_NAME
from dagster_stel.downstream import REFRESH_INPUTS_TAG, REFRESH_TAG
from driver import DagsterSession
from stel_conformance import recordings
from stel_conformance.contract import Build
from stel_conformance.world import World

_NOTES = dg.AssetKey(["dbt_ml_shop", "notes"])


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path, "chain", real=None)


def _project(*, source_name: str | None = None, target: str | None = None) -> StelProject:
    return StelProject(
        project_dir="/p",
        command=["stel"],
        manifest_path=recordings.manifest_path(search=False),
        source_name=source_name,
        target=target,
    )


def test_assets_are_keyed_like_the_dbt_sources_and_checked_where_tested() -> None:
    assets = build_stel_assets(_project())

    assert set(assets.keys) == {
        dg.AssetKey(["dbt_ml_shop", name]) for name in ("notes", "totals", "digest")
    }
    assert assets.asset_deps[dg.AssetKey(["dbt_ml_shop", "totals"])] == {_NOTES}
    assert assets.check_keys == {dg.AssetCheckKey(_NOTES, CHECK_NAME)}
    assert assets.op.pool == "stel_shop"


def test_a_source_name_and_a_target_change_the_keys_and_the_pool() -> None:
    assets = build_stel_assets(_project(source_name="raw", target="prod"))

    assert dg.AssetKey(["raw", "notes"]) in assets.keys
    assert assets.op.pool == "stel_shop_prod"


def test_a_downstream_the_project_does_not_declare_is_refused() -> None:
    with pytest.raises(dg.DagsterInvalidDefinitionError, match="dashbord"):
        build_stel_downstream_sensor(_project(), assets={"dashbord": [dg.AssetKey("x")]})


def test_a_sensor_with_nothing_to_refresh_is_refused() -> None:
    with pytest.raises(dg.DagsterInvalidDefinitionError, match="notes_board"):
        build_stel_downstream_sensor(_project(), assets={"notes_board": []})


def test_building_one_asset_selects_one_model(world: World) -> None:
    session = DagsterSession(world.scenario)
    world.given("first")

    result = dg.materialize(
        [session.build_assets], instance=session.instance, selection=[_NOTES]
    )

    assert result.success
    (call,) = world.calls()
    assert call[call.index("--select") + 1] == "notes"
    materialized = {event.asset_key for event in result.get_asset_materialization_events()}
    assert materialized == {_NOTES}  # the other rows stel printed are not this run's


@pytest.mark.parametrize(
    "tag", ["dagster/schedule_name", "dagster/sensor_name", "dagster/from_automation_condition"]
)
def test_an_approval_on_a_run_nobody_typed_is_refused_before_stel_starts(
    world: World, tag: str
) -> None:
    """An approval a schedule carries is given to every deletion, for ever."""
    session = DagsterSession(world.scenario)
    world.given("first")
    op = session.build_assets.op.name

    result = dg.materialize(
        [session.build_assets],
        instance=session.instance,
        run_config={"ops": {op: {"config": {"accept_cost": True}}}},
        tags={tag: "nightly"},
        raise_on_error=False,
    )

    assert not result.success
    assert world.calls() == []


def test_a_model_that_did_not_change_is_observed_with_its_version(world: World) -> None:
    session = DagsterSession(world.scenario)
    world.given("first", "unchanged")
    session.build(Build())

    result = dg.materialize([session.build_assets], instance=session.instance)

    (observation,) = result.get_asset_observation_events()
    assert observation.asset_key == _NOTES
    version = recordings.load("chain")["unchanged"].payload["results"][0]["data_version"]
    assert observation.asset_observation_data.asset_observation.tags == {
        "dagster/data_version": version
    }


def test_a_failed_test_is_a_failed_check_with_stel_s_message(tmp_path: Path) -> None:
    world = World(tmp_path, "tested", real=None)
    session = DagsterSession(world.scenario)
    world.given("test_fails")

    result = dg.materialize([session.build_assets], instance=session.instance, raise_on_error=False)

    (evaluation,) = result.get_asset_check_evaluations()
    assert evaluation.asset_key == _NOTES
    assert not evaluation.passed
    assert evaluation.severity == dg.AssetCheckSeverity.ERROR
    assert "matches_regex(note_id)" in str(evaluation.metadata["stel/messages"].value)


def test_a_refresh_that_is_under_way_is_not_asked_for_again(world: World) -> None:
    """A second build while dbt is still running must not start dbt twice."""
    session = DagsterSession(world.scenario)
    world.given("first")
    dg.materialize([session.build_assets], instance=session.instance)
    context = dg.build_sensor_context(instance=session.instance, definitions=session.definitions)
    requests = {
        request.tags[REFRESH_TAG]: request
        for request in session.sensor.evaluate_tick(context).run_requests or []
    }
    board = requests["shop/notes_board"]
    create_run_for_test(
        session.instance, status=dg.DagsterRunStatus.STARTED, tags=dict(board.tags)
    )

    again = session.sensor.evaluate_tick(
        dg.build_sensor_context(instance=session.instance, definitions=session.definitions)
    )

    asked = {request.tags[REFRESH_TAG] for request in again.run_requests or []}
    assert asked == {"shop/totals_mart", "shop/digest_mail"}
    assert board.tags[REFRESH_INPUTS_TAG]


def test_a_revoke_shares_the_pool_of_the_builds_and_needs_a_target() -> None:
    project = _project(target="prod")

    (node,) = build_stel_revoke_job(project).all_node_defs
    assert isinstance(node, dg.OpDefinition)
    assert node.pool == build_stel_assets(project).op.pool == "stel_shop_prod"
    # Otherwise a project that lets the profile choose would fail every night.
    with pytest.raises(dg.DagsterInvalidDefinitionError, match="target"):
        build_stel_revoke_job(_project())


@pytest.fixture
def revoking(tmp_path: Path) -> tuple[World, DagsterSession]:
    world = World(tmp_path, "revoked", real=None)
    return world, DagsterSession(dataclasses.replace(world.scenario, target="dev"))


def test_a_revoke_is_tried_again_only_when_stel_is_busy(
    revoking: tuple[World, DagsterSession],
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
    revoking: tuple[World, DagsterSession],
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
    # The share's id names what a person took back, and Dagster keeps its log.
    assert payload["revocations"][0]["share_id"] not in unfinished.metadata


def test_a_killed_revoke_says_it_is_still_due(revoking: tuple[World, DagsterSession]) -> None:
    world, session = revoking
    world.reply(world.recorded("revoke").payload, 137, behavior="cut")

    killed = session.revoke()

    assert killed.state == "failed"
    assert "stays due" in killed.log
    assert killed.refreshed == ()
