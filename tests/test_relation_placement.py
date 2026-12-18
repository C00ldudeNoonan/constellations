"""Placing a model or the query log in another schema (issue #941, ADR-0078).

The reason to place a relation is to give it grants of its own, so what these
pin is that *every* table holding its rows follows it, and that a placement
which would not move anything is refused rather than ignored.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from stel.adapters import AdapterError, WarehouseAdapter, create_adapter, parse_warehouse_config
from stel.adapters.base import owning_relation, staging_table_name
from stel.adapters.bigquery import BigQueryAdapter
from stel.checks.runner import run_project_tests
from stel.config.loader import load_project
from stel.dbt_export import build_dbt_sources
from stel.manifest import build_manifest
from stel.plan import plan_project
from stel.profile import ProfileError, resolve_profile
from stel.runner import run_project
from stel.synth import generate_invoices

pytestmark = pytest.mark.e2e

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PLACED = {"raw_invoices": "restricted", "stel_mcp_query_log": "restricted"}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "invoice_pipeline"
    shutil.copytree(
        EXAMPLES / "invoice_pipeline",
        root,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    generate_invoices(5, root / "data" / "invoices", seed=1)
    return root


def _place(root: Path, placed: dict[str, str], **warehouse: Any) -> None:
    path = root / "profiles.yml"
    profiles = yaml.safe_load(path.read_text(encoding="utf-8"))
    target = profiles["invoice_pipeline"]["outputs"]["dev"]
    target["warehouse"] |= {"relation_schemas": placed, **warehouse}
    target["mcp_query_log"] = {"enabled": True}
    path.write_text(yaml.safe_dump(profiles), encoding="utf-8")


def _adapter(root: Path) -> WarehouseAdapter:
    project, _, _ = load_project(root)
    return create_adapter(resolve_profile(project, root).warehouse, project_dir=root)


def _tables(adapter: WarehouseAdapter, schema: str) -> list[str]:
    return adapter.list_all_tables(schema)


def test_a_placed_model_is_written_and_read_in_its_own_schema(project: Path) -> None:
    _place(project, PLACED)

    run_project(project)
    second = run_project(project)

    with _adapter(project) as adapter:
        assert "raw_invoices" in _tables(adapter, "restricted")
        assert "raw_invoices" not in _tables(adapter, "stel")
        # The unplaced downstream read it through ref() and stayed put, and
        # stel's own state stays with the target.
        assert {"invoice_summary", "stel_state"} <= set(_tables(adapter, "stel"))
        assert "stel_state" not in _tables(adapter, "restricted")
        assert "raw_invoices" in adapter.list_tables()
    raw = {m.model_name: m for m in second}["raw_invoices"]
    assert (raw.documents_processed, raw.documents_skipped) == (0, 5)


def test_moving_a_model_rebuilds_it_where_it_now_belongs(project: Path) -> None:
    """State alone must not satisfy a run: the old copy is left behind and the
    placed table does not exist yet (the #859 rule, across schemas)."""
    run_project(project)
    _place(project, PLACED)
    # The plan agrees, though the old copy is still in the target's schema
    # (ALE-1039).
    plans = {m.name: m for m in plan_project(project).models}
    assert plans["raw_invoices"].status == "rebuild"

    result = run_project(project)

    raw = {m.model_name: m for m in result}["raw_invoices"]
    assert raw.documents_processed == 5
    with _adapter(project) as adapter:
        assert adapter.row_count("raw_invoices") == 5
        assert "raw_invoices" in _tables(adapter, "restricted")


def test_failing_rows_are_stored_beside_the_relation_they_came_from(
    project: Path,
) -> None:
    path = project / "models" / "raw_invoices.yml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "      - matches_regex: {column: vendor, pattern: '^$'}\n",
                    encoding="utf-8")
    _place(project, PLACED)
    run_project(project)

    run_project_tests(project, select="raw_invoices", store_failures=True)

    with _adapter(project) as adapter:
        def failures(schema: str) -> list[str]:
            return [t for t in _tables(adapter, schema) if t.startswith("stel_test_")]

        assert failures("restricted")
        assert not failures("stel")


def test_emitted_artifacts_name_the_placed_schema(project: Path) -> None:
    _place(project, PLACED)

    sources = build_dbt_sources(project)["sources"]
    by_schema = {s["schema"]: [t["name"] for t in s["tables"]] for s in sources}
    assert by_schema["restricted"] == ["raw_invoices"]
    assert "raw_invoices" not in by_schema["stel"]
    assert build_manifest(project)


@pytest.mark.parametrize(
    ("placed", "message"),
    [
        ({"raw_invoice": "restricted"}, "neither a model"),
        ({"raw_invoices": "bad-schema"}, "Placed schema"),
    ],
)
def test_a_placement_that_would_move_nothing_is_refused(
    project: Path, placed: dict[str, str], message: str
) -> None:
    _place(project, placed)

    with pytest.raises(ProfileError, match=message):
        run_project(project)


def test_a_model_that_would_follow_a_placed_one_by_name_is_refused(
    project: Path,
) -> None:
    other = (project / "models" / "monthly_totals.yml")
    text = other.read_text(encoding="utf-8")
    other.write_text(
        text.replace("name: monthly_totals", "name: raw_invoices__monthly"),
        encoding="utf-8",
    )
    _place(project, PLACED)

    with pytest.raises(ProfileError, match="would follow placed model"):
        run_project(project)


def test_an_adapter_that_cannot_place_refuses(project: Path) -> None:
    _place(project, PLACED, type="snowflake", account="a", user="u", database="d",
           warehouse="w", method="externalbrowser")
    path = project / "profiles.yml"
    profiles = yaml.safe_load(path.read_text(encoding="utf-8"))
    del profiles["invoice_pipeline"]["outputs"]["dev"]["warehouse"]["path"]
    path.write_text(yaml.safe_dump(profiles), encoding="utf-8")

    with pytest.raises(ProfileError, match="cannot place a relation"):
        run_project(project)


@pytest.mark.parametrize(
    "table",
    [
        "raw",
        "stel_staging__raw__0123456789ab",
        "raw__topics",
        "stel_staging__raw__topics__0123456789ab",
        "stel_test_failures__raw__not_null__id",
    ],
)
def test_every_table_holding_a_placed_relations_rows_follows_it(table: str) -> None:
    assert owning_relation(table, {"raw"}) == "raw"


def test_stels_own_tables_stay_with_the_target() -> None:
    for table in ("stel_state", staging_table_name("guard_baseline"), "rawer"):
        assert owning_relation(table, {"raw"}) is None


class _Dataset:
    def __init__(self, location: str) -> None:
        self.location = location


class _Datasets:
    def __init__(self, datasets: dict[str, _Dataset]) -> None:
        self.datasets = datasets
        self.created: list[str] = []

    def get_dataset(self, dataset_id: str) -> _Dataset:
        from google.api_core.exceptions import NotFound

        if dataset_id not in self.datasets:
            raise NotFound(dataset_id)
        return self.datasets[dataset_id]

    def create_dataset(self, dataset: Any, exists_ok: bool = False) -> None:
        self.created.append(dataset.dataset_id)


@pytest.mark.parametrize(
    ("datasets", "message"),
    [
        ({"proj.ds": _Dataset("US")}, "does not exist"),
        ({"proj.ds": _Dataset("US"), "proj.other": _Dataset("EU")}, "across locations"),
    ],
)
def test_bigquery_never_creates_a_placed_dataset(
    datasets: dict[str, _Dataset], message: str
) -> None:
    """A dataset stel made would carry the project's grants, not the ones the
    placement was declared to get."""
    adapter = create_adapter(
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "dataset": "ds",
                "relation_datasets": {"raw": "other"},
            }
        )
    )
    client = _Datasets(datasets)
    assert isinstance(adapter, BigQueryAdapter)
    adapter._client = client

    assert adapter.table_ref("raw") == "`proj`.`other`.`raw`"
    assert adapter.table_ref("stel_state") == "`proj`.`ds`.`stel_state`"
    with pytest.raises(AdapterError, match=message):
        adapter._ensure_schema()
    assert client.created == ["ds"]
