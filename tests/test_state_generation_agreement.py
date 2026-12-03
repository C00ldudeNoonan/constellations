"""Publication state must describe the generation that is served (#856, ALE-869).

State is receipt-gated and advances with every landed write, while the served
pointer can be handed back to an older generation. When the two disagree an
incremental run skips rows the served collection never received and reports
`ready` over superseded text.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import lancedb
import pytest
from click.testing import CliRunner

from stel.adapters import create_adapter
from stel.cli import cli
from stel.cli_services.serving import resolve_serving_scope
from stel.retrieval import RetrievalError, ServingCoordinator
from stel.retrieval.lancedb import LanceDBStore
from stel.runner import RunError, run_project
from tests.support_retrieval import materialize_upstream, sample_rows, write_project

pytestmark = pytest.mark.e2e

_COLLECTION = "retrieval_demo__dev__context"


def _mirrored_project(root: Path) -> None:
    write_project(root)
    profile = root / "profiles.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8").replace(
            "            path: target/lancedb\n",
            "            path: target/lancedb\n"
            "            identity: demo-store\n"
            "            mirror: mirror\n",
        ),
        encoding="utf-8",
    )


def _ledger(root: Path) -> Any:
    scope, resolved = resolve_serving_scope(
        root, profiles_dir=None, target=None, model_name="context_search"
    )
    with create_adapter(resolved.warehouse, project_dir=root) as adapter:
        return ServingCoordinator(adapter, ensure_schema=True).status(scope)


def _texts(root: Path) -> list[str]:
    served = _ledger(root).active_collection or _COLLECTION
    table = lancedb.connect(str(root / "target" / "lancedb")).open_table(served)
    return sorted(table.to_arrow().column("text").to_pylist())


def test_restore_after_a_failed_in_place_publish_does_not_serve_superseded_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """COORD-02: rows land, the index step fails, the store is lost, the mirror
    (older) is restored; the next run must republish what the mirror lacks."""
    _mirrored_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    run_project(tmp_path, select="context_search")

    materialize_upstream(tmp_path, sample_rows(version=2))
    real = LanceDBStore.ensure_indexes

    def failing(self: LanceDBStore, spec: Any) -> Any:
        raise RetrievalError("index step failed")

    monkeypatch.setattr(LanceDBStore, "ensure_indexes", failing)
    with pytest.raises(RunError):
        run_project(tmp_path, select="context_search")
    monkeypatch.setattr(LanceDBStore, "ensure_indexes", real)

    shutil.rmtree(tmp_path / "target" / "lancedb")
    restored = CliRunner().invoke(
        cli,
        ["serving", "restore", "context_search", "--project-dir", str(tmp_path), "--target", "dev"],
    )
    # The mirror holds the older generation, so the restore refuses rather
    # than serve it under state that is ahead of it.
    assert restored.exit_code == 1
    assert "older generation" in restored.output
    run_project(tmp_path, select="context_search")
    assert _ledger(tmp_path).status == "ready"
    assert _texts(tmp_path) == ["inflation declined", "output expanded"]


class _Killed(BaseException):
    """A publisher dying: nothing in the run's own error handling catches it."""


def test_recover_after_a_crash_between_state_swap_and_activation_republishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """COORD-08: the rebuild's state is swapped into the serving scope, the
    publisher is killed before activation, and the pointer still names the old
    collection. Recovery must not leave state describing the unserved one."""
    _mirrored_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    run_project(tmp_path, select="context_search")

    materialize_upstream(tmp_path, sample_rows(version=2))

    def killed(self: ServingCoordinator, *args: Any, **kwargs: Any) -> None:
        raise _Killed

    monkeypatch.setattr(ServingCoordinator, "mark_ready", killed)
    with pytest.raises(_Killed):
        run_project(tmp_path, select="context_search", full_refresh=True)
    monkeypatch.undo()

    recovered = CliRunner().invoke(
        cli,
        [
            "serving", "recover", "context_search", "--project-dir", str(tmp_path),
            "--target", "dev", "--owner-terminated",
        ],
    )
    assert recovered.exit_code == 0, recovered.output
    run_project(tmp_path, select="context_search")
    assert _ledger(tmp_path).status == "ready"
    assert _texts(tmp_path) == ["inflation declined", "output expanded"]
