"""The cases of ADR-0096's conformance table, written once for every integration.

A package runs them by importing this module into one of its test files and
supplying a `conformance_driver` fixture (`contract.Driver`):

    # conftest.py
    pytest.register_assert_rewrite("stel_conformance.suite")

    # test_conformance.py
    from stel_conformance.suite import *  # noqa: F403

Each test is named for its row in the table. A case marked **R** there also
runs against a real stel when `STEL_CONFORMANCE_STEL` holds the command that
starts one; otherwise that half is skipped.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from . import processes, recordings
from .contract import Build, Driver, Observed
from .project import DOWNSTREAMS, MODELS, TARGET
from .world import World, real_command

_APPROVAL_OPTIONS = ("--approve-source-deletions", "--accept-reprocess", "--accept-cost")
_MakeWorld = Callable[[str], World]
_EACH_ONCE = Counter(list(DOWNSTREAMS))


@pytest.fixture(params=["stub", "real"])
def anywhere(request: pytest.FixtureRequest, tmp_path: Path) -> _MakeWorld:
    """A world for a case marked R: the stub, and then a real stel."""
    real = real_command() if request.param == "real" else None
    if request.param == "real" and real is None:
        pytest.skip("no real stel: STEL_CONFORMANCE_STEL is not set")
    return lambda sequence: World(tmp_path, sequence, real=real)


@pytest.fixture
def stubbed(tmp_path: Path) -> _MakeWorld:
    return lambda sequence: World(tmp_path, sequence, real=None)


def _refreshes(*observed: Observed) -> Counter[str]:
    return Counter(name for one in observed for name in one.refreshed)


def _select(call: list[str]) -> set[str]:
    return set(call[call.index("--select") + 1].split())


def test_01_a_first_build_reports_every_model_and_refreshes_each_downstream_once(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("chain")
    session = conformance_driver(world.scenario)
    world.given("first")
    first = session.build(Build())

    assert first.state == "success", first.log
    assert first.published == frozenset(MODELS)
    assert _refreshes(first) == _EACH_ONCE
    (call,) = world.calls()
    assert call[:2] == ["build", "--json"]
    # By name, never by tag: an unknown name fails, an unmatched tag does not.
    assert _select(call) == set(MODELS)
    assert not set(call) & set(_APPROVAL_OPTIONS)


def test_02_the_same_build_again_refreshes_nothing_that_did_not_change(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("chain")
    session = conformance_driver(world.scenario)
    world.given("first")
    session.build(Build())
    world.given("unchanged")
    again = session.build(Build())

    assert again.state == "success", again.log
    # `notes` is incremental and had nothing to do. The other two are `full`
    # models, which stel writes, and gives a new version, on every build.
    assert "notes" not in again.published
    assert "notes_board" not in again.refreshed
    assert _refreshes(again) == Counter(["totals_mart", "digest_mail"])


def test_03_a_model_that_raises_fails_the_run_and_keeps_what_was_published(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("recovery")
    session = conformance_driver(world.scenario)
    world.given("totals_raises")
    failed = session.build(Build())

    assert failed.state == "failed"
    assert failed.published == frozenset({"notes"})
    assert _refreshes(failed) == Counter(["notes_board"])
    assert len(world.calls()) == 1  # stel did not say a retry would help


def test_04_a_retry_that_passes_refreshes_each_downstream_once_overall(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("recovery")
    session = conformance_driver(world.scenario)
    world.given("totals_raises")
    failed = session.build(Build())
    world.given("totals_recovers")
    passed = session.build(Build())

    assert passed.state == "success", passed.log
    # `notes` reports no rows the second time. Its downstream was refreshed
    # from the first run and must not be again; the others are due only now.
    assert _refreshes(failed, passed) == _EACH_ONCE
    assert "notes" not in passed.published


def test_05_a_fixed_test_refreshes_what_the_failed_one_held_back(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("tested")
    session = conformance_driver(world.scenario)
    world.given("test_fails")
    failed = session.build(Build())

    assert failed.state == "failed"
    assert failed.published == frozenset()
    assert failed.refreshed == ()

    world.given("test_fixed")
    fixed = session.build(Build())

    assert fixed.state == "success", fixed.log
    # No new data, so no rows written: only the version says `notes` is new here.
    assert "notes" in fixed.published
    assert _refreshes(fixed) == _EACH_ONCE


def test_06_a_refused_deletion_fails_once_and_shows_what_a_person_should_do(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("guarded")
    session = conformance_driver(world.scenario)
    world.given("first")
    session.build(Build())
    world.given("deletion_refused")
    refused = session.build(Build())

    assert refused.state == "failed"
    assert refused.refreshed == ()
    assert recordings.APPROVAL.search(refused.log), refused.log
    calls = world.calls()
    assert len(calls) == 2  # the first build, and one refused: never retried
    assert not any(set(call) & set(_APPROVAL_OPTIONS) for call in calls)


def test_07_an_approval_is_passed_through_and_a_spent_one_is_not_retried(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("guarded")
    session = conformance_driver(world.scenario)
    world.given("first")
    session.build(Build())
    world.given("deletion_refused")
    refused = session.build(Build())
    found = recordings.APPROVAL.search(refused.log)
    assert found, refused.log
    approval = Build(approve_source_deletions=(found.group(1),))

    world.given("deletion_approved")
    approved = session.build(approval)
    world.given("approval_reused")
    spent = session.build(approval)

    assert approved.state == "success", approved.log
    assert spent.state == "failed"
    calls = world.calls()
    assert len(calls) == 4
    for call in calls[2:]:
        at = call.index("--approve-source-deletions")
        assert call[at + 1] == found.group(1)
        assert call.count("--approve-source-deletions") == 1


def test_08_busy_is_tried_again_with_the_same_command(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    busy = recordings.load("held")["busy"]
    world.reply(busy.payload, busy.exit_code)
    world.reply(busy.payload, busy.exit_code)
    world.given("first")
    built = session.build(Build())

    assert built.state == "success", built.log
    first, second, third = world.calls()
    assert first == second == third
    assert _refreshes(built) == _EACH_ONCE


def test_09_busy_for_ever_stops_at_the_limit_and_names_the_recovery_command(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    busy = recordings.load("held")["busy"]
    world.reply(busy.payload, busy.exit_code, for_ever=True)
    stuck = session.build(Build())

    assert stuck.state == "failed"
    assert len(world.calls()) == 1 + world.scenario.max_retries
    assert "stel writer-claim status" in stuck.log


@pytest.mark.parametrize(("retryable", "calls"), [(False, 1), (True, 3)])
def test_10_a_failure_is_retried_only_when_stel_says_it_is_retryable(
    stubbed: _MakeWorld, conformance_driver: Driver, retryable: bool, calls: int
) -> None:
    world = stubbed("recovery")
    session = conformance_driver(world.scenario)
    raised = world.recorded("totals_raises")
    payload = raised.changed()
    # Real stel says this for a provider that asks to be called again later.
    payload["metadata"]["error"]["retryable"] = retryable
    world.reply(payload, raised.exit_code, for_ever=True)
    failed = session.build(Build())

    assert failed.state == "failed"
    assert len(world.calls()) == calls  # the first, and `max_retries` more


def test_11_a_config_error_fails_once_with_what_stel_said(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("broken")
    session = conformance_driver(world.scenario)
    world.given("config_error")
    failed = session.build(Build())

    assert failed.state == "failed"
    assert len(world.calls()) == 1
    assert "models.0.nme" in failed.log  # stel's own words, not a summary of them


def test_12_a_killed_build_is_no_result_and_the_next_one_reports_everything(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    first = world.recorded("first")
    world.reply(first.payload, 137, behavior="cut")
    killed = session.build(Build())

    assert killed.state == "failed"
    assert "no result" in killed.log
    assert "JSONDecodeError" not in killed.log
    assert killed.published == frozenset()
    assert killed.refreshed == ()
    assert len(world.calls()) == 1

    world.given("first")
    after = session.build(Build())
    assert after.published == frozenset(MODELS)
    assert _refreshes(after) == _EACH_ONCE


def test_13_a_cancelled_build_is_interrupted_once_and_leaves_nothing_running(
    anywhere: _MakeWorld, conformance_driver: Driver
) -> None:
    world = anywhere("chain")
    session = conformance_driver(world.scenario)
    started = world.hang()
    cancelled = session.build(Build(cancel_when=started))

    assert cancelled.state == "cancelled", cancelled.log
    assert len(world.calls()) == 1  # not retried
    pids = world.hung_pids()
    assert pids
    assert all(processes.wait_until_gone(pid, seconds=5) for pid in pids)
    if not world.real:
        # One polite request first. Windows has no SIGINT to send to another
        # process group; Ctrl+Break is its nearest signal.
        polite = signal.Signals.SIGINT.name if os.name != "nt" else "SIGBREAK"
        assert world.signals()[:1] == [polite]
        assert world.signals().count(polite) == 1

    world.stop_hanging()
    world.given("first")
    after = session.build(Build())
    assert after.state == "success", after.log


@pytest.mark.parametrize("limited", [True, False], ids=["limited", "unlimited"])
def test_14_two_builds_at_once_wait_or_are_busy_and_do_not_mix(
    anywhere: _MakeWorld, conformance_driver: Driver, limited: bool
) -> None:
    world = anywhere("chain")
    session = conformance_driver(world.scenario)
    overlap = world.overlap(limited=limited)
    calls_before_release: list[int] = []

    def release() -> None:
        calls_before_release.append(len(world.calls()))
        overlap.release()

    first, second = session.build_twice_at_once(dataclasses.replace(overlap, release=release))

    assert first.state == "success", first.log
    assert first.published == frozenset(MODELS)
    if limited:
        # The orchestrator held the second back, so stel was not started for it.
        assert calls_before_release == [1]
        assert second.state == "success", second.log
        assert "notes" not in second.published
    else:
        # stel refused it each time, while the first was still running.
        assert calls_before_release == [2 + world.scenario.max_retries]
        assert second.state == "failed"
        assert "busy" in second.log
        assert "stel writer-claim status" in second.log
        assert second.published == frozenset()
        assert _refreshes(first, second) == _EACH_ONCE
    assert _refreshes(first, second)["notes_board"] == 1
    assert set(_refreshes(first, second)) == set(DOWNSTREAMS)

    world.given("unchanged")
    after = session.build(Build())
    assert after.state == "success", after.log
    # What the two left behind is whole: `notes` has nothing new to report.
    assert "notes" not in after.published
    assert "notes_board" not in after.refreshed


def test_15_a_model_with_no_row_fails_the_run_even_at_exit_0(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    first = world.recorded("first")
    payload = first.changed()
    payload["results"] = [row for row in payload["results"] if row["model_name"] != "digest"]
    world.reply(payload, 0)
    short = session.build(Build())

    assert short.state == "failed"
    assert "digest" in short.log


def test_16_an_unknown_schema_version_is_refused_before_anything_is_reported(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    first = world.recorded("first")
    payload = first.changed()
    payload["metadata"]["schema_version"] = 99
    world.reply(payload, first.exit_code)
    refused = session.build(Build())

    assert refused.state == "failed"
    assert "schema_version" in refused.log
    assert refused.published == frozenset()
    assert refused.refreshed == ()


def test_17_a_refresh_that_failed_is_tried_again_after_the_next_build(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    world.given("first")
    first = session.build(Build(failing_refreshes=frozenset({"notes_board"})))
    world.given("unchanged")
    again = session.build(Build())

    assert "notes_board" in first.refreshed
    # Nothing about `notes` changed, and its downstream is still owed.
    assert "notes" not in again.published
    assert again.refreshed.count("notes_board") == 1


def test_18_a_stale_result_file_is_not_read(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    stale = world.root / "target" / "run_results.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    # A build that passed, left behind by an earlier run.
    stale.write_text(json.dumps(world.recorded("first").payload), encoding="utf-8")
    broken = recordings.load("broken")["config_error"]
    world.reply(broken.payload, broken.exit_code)
    failed = session.build(Build())

    assert failed.state == "failed"
    assert failed.published == frozenset()
    assert failed.refreshed == ()


def test_19_only_allow_listed_fields_reach_the_orchestrator(
    stubbed: _MakeWorld, conformance_driver: Driver, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_result, in_environment = "marker-in-the-result", "marker-in-the-environment"
    monkeypatch.setenv("STEL_CONFORMANCE_SECRET", in_environment)
    world = stubbed("chain")
    session = conformance_driver(world.scenario)
    first = world.recorded("first")
    payload = first.changed()
    payload["not_in_the_contract"] = in_result
    payload["metadata"]["target"]["location"] = in_result
    for row in payload["results"]:
        # `errors` carries the text of an exception a project's transform raised.
        row["errors"] = [in_result]
        row["not_in_the_contract"] = {"nested": in_result}
        row["artifact_metadata"] = {"note": in_result}
    world.reply(payload, first.exit_code)
    built = session.build(Build())

    assert built.published == frozenset(MODELS)
    assert built.metadata  # something was stored, so the next two lines mean something
    assert in_result not in built.metadata
    assert in_environment not in built.metadata


def test_20_the_graph_is_the_same_with_and_without_a_search_model(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("chain")
    plain = conformance_driver(world.scenario)
    with_search = conformance_driver(
        dataclasses.replace(world.scenario, manifest=recordings.manifest_path(search=True))
    )

    chain = {("notes", "totals"), ("totals", "digest")}
    assert plain.edges == chain
    assert with_search.edges == chain | {("notes", "notes_search")}
    assert "stel" not in sys.modules


def test_21_a_revoke_run_twice_refreshes_each_downstream_after_the_first_only(
    stubbed: _MakeWorld, conformance_driver: Driver
) -> None:
    world = stubbed("revoked")
    session = conformance_driver(dataclasses.replace(world.scenario, target=TARGET))
    world.given("first")
    session.build(Build())
    world.given("revoke")
    first = session.revoke()
    world.given("revoke_again")
    again = session.revoke()

    assert first.state == "success", first.log
    assert again.state == "success", again.log
    assert _refreshes(first) == _EACH_ONCE
    assert again.refreshed == ()
    # stel decides what is due: no session, no age and no approval is passed.
    where = ["--project-dir", str(world.root), "--target", TARGET]
    assert world.calls()[1:] == [["revoke", "--json", *where]] * 2


__all__ = ["anywhere", "stubbed", *(name for name in dir() if name.startswith("test_"))]
