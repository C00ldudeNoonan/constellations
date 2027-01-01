"""The Dagster page's example is run, not only read."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import dagster as dg
from stel_conformance import recordings

_PAGE = Path(__file__).resolve().parents[3] / "docs" / "orchestration-dagster.md"


def _run_example(heading: str, tmp_path: Path) -> dict[str, object]:
    """Run the first Python block under `heading`, on a project that has a manifest."""
    page = _PAGE.read_text(encoding="utf-8")
    example = re.search(rf"## {heading}\n.*?```python\n(.*?)```", page, re.DOTALL)
    assert example is not None
    target = tmp_path / "target"
    target.mkdir()
    shutil.copy(recordings.manifest_path(search=False), target / "manifest.json")
    code = example.group(1)
    assert '"/opt/pipelines/shop"' in code
    code = code.replace('"/opt/pipelines/shop"', repr(str(tmp_path)))

    names: dict[str, object] = {}
    exec(compile(code, str(_PAGE), "exec"), names)
    return names


def test_the_revoke_job_on_the_dagster_page_loads(tmp_path: Path) -> None:
    names = _run_example("Delete what people took back", tmp_path)

    job, nightly = names["revoke_shares"], names["nightly"]
    assert isinstance(job, dg.JobDefinition)
    assert isinstance(nightly, dg.ScheduleDefinition)
    dg.Definitions.validate_loadable(dg.Definitions(jobs=[job], schedules=[nightly]))


def test_the_definitions_on_the_dagster_page_load(tmp_path: Path) -> None:
    names = _run_example("Define the assets", tmp_path)

    defs = names["defs"]
    assert isinstance(defs, dg.Definitions)
    dg.Definitions.validate_loadable(defs)
    assert defs.resolve_sensor_def("stel_downstream_shop")
    assert defs.resolve_schedule_def("build_shop")
