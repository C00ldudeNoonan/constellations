"""`mark_ready` must not report a landed activation as failed (#919, COORD-05).

`_finish` activates and releases the claim in one UPDATE, then reads the row
back. A second publisher that claims between the two moves the fencing token,
and the read-back used to read that as "my activation did not land": the run
raised, and its failure path cleared the serving state of a generation that
was in fact live.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from stel.adapters import create_adapter
from stel.adapters.duckdb import DuckDBAdapter
from stel.cli_services.serving import resolve_serving_scope
from stel.retrieval import ServingCoordinator
from stel.retrieval.coordination import PublishLease, StaleServingLeaseError
from stel.runner import RunError, run_project
from tests.support_retrieval import materialize_upstream, sample_rows, write_project

pytestmark = pytest.mark.e2e


def _scope_and_resolved(root: Path) -> tuple[Any, Any]:
    return resolve_serving_scope(
        root, profiles_dir=None, target=None, model_name="context_search"
    )


def _inject_claim_after_activation(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> list[PublishLease]:
    """Run a second publisher's claim right after `_finish`'s activation UPDATE."""
    scope, _ = _scope_and_resolved(root)
    claimed: list[PublishLease] = []
    real = DuckDBAdapter.execute

    def execute(self: DuckDBAdapter, sql: str, params: list[Any] | None = None) -> Any:
        result = real(self, sql, params)
        if "completed_at = CURRENT_TIMESTAMP" in sql and "publication_id = NULL" in sql:
            if not claimed:
                claimed.append(
                    ServingCoordinator(self, ensure_schema=False).acquire_publish(
                        scope,
                        expected_code_version="other",
                        config_fingerprint="other",
                        preserves_active_generation=True,
                        excludes_readers=False,
                    )
                )
        return result

    monkeypatch.setattr(DuckDBAdapter, "execute", execute)
    return claimed


def test_a_claim_between_activation_and_readback_does_not_fail_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    run_project(tmp_path, select="context_search")
    materialize_upstream(tmp_path, sample_rows(version=2))

    claimed = _inject_claim_after_activation(monkeypatch, tmp_path)
    run_project(tmp_path, select="context_search", full_refresh=True)
    monkeypatch.undo()
    assert claimed, "the second publisher's claim was never injected"

    scope, resolved = _scope_and_resolved(tmp_path)
    with create_adapter(resolved.warehouse, project_dir=tmp_path) as adapter:
        coordinator = ServingCoordinator(adapter, ensure_schema=False)
        entry = coordinator.status(scope)
        # The activation landed: the ledger names the new generation.
        assert entry.active_generation is not None
        # And the state it was swapped to describes it, so nothing is rebuilt.
        assert adapter.state_code_version_counts(scope)
        coordinator.mark_failed(claimed[0], safe_error_code="test_cleanup")

    rerun = run_project(tmp_path, select="context_search")
    assert rerun[0].rows_inserted == 0
    assert rerun[0].documents_skipped == 2


def test_a_publish_whose_activation_did_not_land_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The distinction must not collapse to "never raise": a reassigned claim
    whose activation never wrote is still an error."""
    write_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    scope, resolved = _scope_and_resolved(tmp_path)
    with create_adapter(resolved.warehouse, project_dir=tmp_path) as adapter:
        coordinator = ServingCoordinator(adapter, ensure_schema=True)
        mine = coordinator.acquire_publish(
            scope, expected_code_version="v", config_fingerprint="fp",
            preserves_active_generation=True, excludes_readers=False,
        )
        # Authority is reassigned before activation by an administrative
        # recovery followed by a new claim.
        coordinator.recover(scope, owner_terminated=True)
        coordinator.acquire_publish(
            scope, expected_code_version="v", config_fingerprint="fp",
            preserves_active_generation=True, excludes_readers=False,
        )
        with pytest.raises(StaleServingLeaseError):
            coordinator.mark_ready(
                mine, active_generation="g1", config_fingerprint="fp",
                counts=(1, 0, 0, 0),
            )


def test_the_failure_path_does_not_clear_state_after_the_claim_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clear on the failure path is fenced on the claim (#919). Once the
    claim has moved to another publisher, state on the scope may be theirs."""
    write_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    run_project(tmp_path, select="context_search")
    materialize_upstream(tmp_path, sample_rows(version=2))

    scope, _ = _scope_and_resolved(tmp_path)
    claim_lost = False
    cleared_after_loss: list[bool] = []
    real_clear = DuckDBAdapter.clear_state

    def clear_state(self: DuckDBAdapter, target: Any) -> None:
        if claim_lost:
            cleared_after_loss.append(True)
        real_clear(self, target)

    def lose_the_claim(
        self: ServingCoordinator, lease: PublishLease, **kwargs: Any
    ) -> None:
        nonlocal claim_lost
        self.recover(scope, owner_terminated=True)
        self.acquire_publish(
            scope,
            expected_code_version="other",
            config_fingerprint="other",
            preserves_active_generation=True,
            excludes_readers=False,
        )
        claim_lost = True
        raise StaleServingLeaseError("Serving publication authority was reassigned")

    monkeypatch.setattr(DuckDBAdapter, "clear_state", clear_state)
    monkeypatch.setattr(ServingCoordinator, "mark_ready", lose_the_claim)
    with pytest.raises(RunError):
        run_project(tmp_path, select="context_search", full_refresh=True)
    assert cleared_after_loss == []


def test_a_same_second_activation_is_not_mistaken_for_mine_after_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex review of #930: recovery carries the previous activation's stamp
    forward, and two activations can share a second. A timestamp match must not
    read as "my activation landed": the ledger still names the old generation,
    and a false success would let the run retire the collection it serves."""
    write_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    scope, resolved = _scope_and_resolved(tmp_path)
    monkeypatch.setattr("stel.retrieval.coordination.time.time", lambda: 1_700_000_000.0)
    with create_adapter(resolved.warehouse, project_dir=tmp_path) as adapter:
        coordinator = ServingCoordinator(adapter, ensure_schema=True)
        first = coordinator.acquire_publish(
            scope, expected_code_version="v", config_fingerprint="fp",
            preserves_active_generation=True, excludes_readers=False,
        )
        coordinator.mark_ready(
            first, active_generation="old", config_fingerprint="fp",
            counts=(1, 0, 0, 0), active_collection="old_collection",
        )
        mine = coordinator.acquire_publish(
            scope, expected_code_version="v", config_fingerprint="fp",
            preserves_active_generation=True, excludes_readers=False,
        )
        # Recovery and a new claim land after `mark_ready`'s own pre-check
        # and before its activation UPDATE, which then matches no row.
        real = DuckDBAdapter.execute
        raced: list[bool] = []

        def execute(self: DuckDBAdapter, sql: str, params: list[Any] | None = None) -> Any:
            if "publication_id = NULL" in sql and not raced:
                raced.append(True)
                coordinator.recover(scope, owner_terminated=True)
                coordinator.acquire_publish(
                    scope, expected_code_version="v", config_fingerprint="fp",
                    preserves_active_generation=True, excludes_readers=False,
                )
            return real(self, sql, params)

        monkeypatch.setattr(DuckDBAdapter, "execute", execute)
        with pytest.raises(StaleServingLeaseError):
            coordinator.mark_ready(
                mine, active_generation="new", config_fingerprint="fp",
                counts=(1, 0, 0, 0), active_collection="new_collection",
            )
        assert raced
        assert coordinator.status(scope).active_generation == "old"
